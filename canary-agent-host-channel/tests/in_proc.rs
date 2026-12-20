use canary_agent_host_channel::{
    AgentHostChannel, AgentHostMessage, ChannelError, InProcAgentHostChannel, Transcript,
};
use prost::Message;
use std::{future::ready, time::Duration};
use tokio::time::timeout;

const WAIT: Duration = Duration::from_secs(2);

fn transcript(text: &str, finalized: bool) -> AgentHostMessage {
    Transcript {
        text: text.into(),
        finalized,
    }
    .into()
}

#[test]
fn v1_transcript_wire_format() {
    // Field 1 contains Transcript { text: "hi", finalized: true }.
    let bytes = [0x0a, 6, 0x0a, 2, b'h', b'i', 0x10, 1];
    let message = transcript("hi", true);
    assert_eq!(message.encode_to_vec(), bytes);
    assert_eq!(AgentHostMessage::decode(&bytes[..]).unwrap(), message);
}

#[tokio::test]
async fn both_hosts_can_send_while_receiving() {
    timeout(WAIT, async {
        let channel = InProcAgentHostChannel::new(1);
        let frontend = channel.bind().unwrap();
        let backend = channel.bind().unwrap();
        drop(channel);
        let reader = tokio::spawn({
            let frontend = frontend.clone();
            async move { frontend.receive().await }
        });
        let partial = transcript("早", false);
        let final_text = transcript("早上好", true);
        let reply = transcript("hello", true);
        frontend.send(partial.clone()).await.unwrap();
        let mut blocked = frontend.send(final_text.clone());
        tokio::select! {
            biased;
            result = &mut blocked => panic!("send bypassed capacity: {result:?}"),
            _ = ready(()) => {}
        }
        backend.send(reply.clone()).await.unwrap();
        assert_eq!(reader.await.unwrap().unwrap(), Some(reply));
        assert_eq!(backend.receive().await.unwrap(), Some(partial));
        blocked.await.unwrap();
        assert_eq!(backend.receive().await.unwrap(), Some(final_text));
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn close_wakes_blocked_operations_and_preserves_accepted_messages() {
    timeout(WAIT, async {
        let channel = InProcAgentHostChannel::new(1);
        let a = channel.bind().unwrap();
        let b = channel.bind().unwrap();
        let first = transcript("first", false);
        a.send(first.clone()).await.unwrap();
        let mut blocked_send = a.send(transcript("second", true));
        let mut blocked_read = a.receive();
        tokio::select! {
            biased;
            _ = &mut blocked_send => panic!("queue should be full"),
            _ = &mut blocked_read => panic!("inbound queue should be empty"),
            _ = ready(()) => {}
        }
        b.close();
        b.close();
        assert_eq!(blocked_send.await, Err(ChannelError::Closed));
        assert_eq!(blocked_read.await.unwrap(), None);
        assert_eq!(b.receive().await.unwrap(), Some(first));
        assert_eq!(b.receive().await.unwrap(), None);
        assert_eq!(
            b.send(transcript("late", true)).await,
            Err(ChannelError::Closed)
        );
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn dropping_a_peer_drains_its_messages_and_rejects_new_sends() {
    let channel = InProcAgentHostChannel::new(1);
    let a = channel.bind().unwrap();
    let b = channel.bind().unwrap();
    let last = transcript("last", true);
    b.send(last.clone()).await.unwrap();
    drop(b);
    assert_eq!(
        a.send(transcript("late", true)).await,
        Err(ChannelError::Closed)
    );
    assert_eq!(a.receive().await.unwrap(), Some(last));
    assert_eq!(a.receive().await.unwrap(), None);
}

#[tokio::test]
async fn cancelled_waits_leave_the_queues_usable() {
    timeout(WAIT, async {
        let channel = InProcAgentHostChannel::new(1);
        let a = channel.bind().unwrap();
        let b = channel.bind().unwrap();
        tokio::select! {
            biased;
            _ = b.receive() => panic!("unexpected input"),
            _ = ready(()) => {}
        }
        assert_eq!(
            a.send(AgentHostMessage::default()).await,
            Err(ChannelError::MissingBody)
        );
        let message = transcript("kept", true);
        a.send(message.clone()).await.unwrap();
        tokio::select! {
            biased;
            _ = a.send(transcript("cancelled", true)) => panic!("queue should be full"),
            _ = ready(()) => {}
        }
        assert_eq!(b.receive().await.unwrap(), Some(message));
        a.close();
        assert_eq!(b.receive().await.unwrap(), None);
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn each_channel_binds_exactly_two_independent_endpoints() {
    let channel = InProcAgentHostChannel::new(1);
    let first = channel.bind().unwrap();
    let message = transcript("pending", true);
    first.send(message.clone()).await.unwrap();
    let peer = channel.bind().unwrap();
    assert_eq!(peer.receive().await.unwrap(), Some(message));
    assert!(matches!(channel.bind(), Err(ChannelError::AlreadyBound)));
    drop(peer);
    assert!(matches!(channel.bind(), Err(ChannelError::AlreadyBound)));
    assert_eq!(first.receive().await.unwrap(), None);
}

#[tokio::test]
async fn dropping_a_partially_bound_channel_wakes_the_first_endpoint() {
    let channel = InProcAgentHostChannel::new(1);
    let only = channel.bind().unwrap();
    drop(channel);
    assert_eq!(only.receive().await.unwrap(), None);
    assert_eq!(
        only.send(transcript("late", true)).await,
        Err(ChannelError::Closed)
    );
}
