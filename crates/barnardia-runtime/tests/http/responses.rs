use super::fixtures::{ranker, schedule, server};
use barnardia_runtime::{HttpConfig, HttpRanker};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;
use std::time::Duration;

#[test]
fn local_ids_map_back_to_original_ids() {
    let url = server(
        r#"{"choices":[{"message":{"content":"{\"ranking\":[\"D2\",\"D1\"]}"},"finish_reason":"stop"}]}"#,
        "200 OK",
    );

    let result = ranker(url).rerank("question", &schedule());

    assert!(result.complete);
    assert_eq!(result.ids, ["external-b", "external-a"]);
}

#[test]
fn response_limit_handles_content_length_and_chunked_bodies() {
    let make_client = |url, limit| {
        HttpRanker::new(HttpConfig {
            base_url: url,
            model: "test".into(),
            api_key: None,
            timeout: Duration::from_secs(2),
            max_tokens: 128,
            max_response_bytes: limit,
            structured: true,
            best_effort: false,
        })
        .unwrap()
    };
    let body = r#"{"choices":[{"message":{"content":"{\"ranking\":[\"D1\",\"D2\"]}"},"finish_reason":"stop"}]}"#;
    let exact = make_client(server(body, "200 OK"), body.len()).execute("question", &schedule());

    assert!(exact.result.complete);
    let small =
        make_client(server(body, "200 OK"), body.len() - 1).execute("question", &schedule());
    assert!(!small.result.complete);
    assert!(small
        .result
        .reason
        .unwrap()
        .contains("response byte limit exceeded"));
    assert_eq!(small.usage_summary.unknown_total_attempts, 1);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let server = thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let mut bytes = [0; 8192];
        let _ = socket.read(&mut bytes);
        let _ = write!(socket, "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:X}\r\n{}\r\n0\r\n\r\n", body.len(), body);
    });
    let chunked = make_client(url, body.len() - 1).execute("question", &schedule());
    server.join().unwrap();
    assert!(!chunked.result.complete);
    assert!(chunked
        .result
        .reason
        .unwrap()
        .contains("response byte limit exceeded"));
}

#[test]
fn partial_rankings_and_http_errors_fall_back() {
    let cases = [
        (
            r#"{"choices":[{"message":{"content":"{\"ranking\":[\"D2\"]}"},"finish_reason":"stop"}]}"#,
            "200 OK",
        ),
        ("{}", "429 Too Many Requests"),
        (
            r#"{"choices":[{"message":{"content":"{\"ranking\":[\"D1\",\"D2\"]}"},"finish_reason":"length"}]}"#,
            "200 OK",
        ),
    ];
    for (body, status) in cases {
        let result = ranker(server(body, status)).rerank("question", &schedule());
        assert!(!result.complete);
        assert_eq!(result.ids, ["external-a", "external-b"]);
        assert!(result.reason.is_some());
    }
}

#[test]
fn best_effort_keeps_valid_ids_and_replays_without_inventing_a_complete_ranking() {
    use barnardia_core::{Observation, Provenance};
    use barnardia_runtime::{replay, replay_with_policy};
    let url = server(
        r#"{"choices":[{"message":{"content":"{\"ranking\":[\"D2\",\"D2\",\"D999\"]}"},"finish_reason":"stop"}]}"#,
        "200 OK",
    );
    let ranker = HttpRanker::new(HttpConfig {
        base_url: url,
        model: "test".into(),
        api_key: None,
        timeout: Duration::from_secs(2),
        max_tokens: 128,
        max_response_bytes: 1_048_576,
        structured: true,
        best_effort: true,
    })
    .unwrap();
    let plan = schedule();

    let execution = ranker.execute("question", &plan);

    assert!(!execution.result.complete);
    assert_eq!(execution.result.ids, ["external-b", "external-a"]);
    assert_eq!(
        execution.result.provenance,
        [Provenance::PartialWindow, Provenance::RetrievalOrder]
    );
    assert_eq!(
        execution.calls[0].observation,
        Observation::Partial(vec!["external-b".into()])
    );
    assert_eq!(
        replay_with_policy(&plan, &execution.calls, true).unwrap(),
        execution.result
    );
    assert_eq!(
        replay(&plan, &execution.calls).unwrap().ids,
        ["external-a", "external-b"]
    );
}

#[test]
fn omitted_schema_constraints_still_require_a_complete_permutation() {
    use barnardia_runtime::RequestProfile;
    for response in [
        r#"{"choices":[{"message":{"content":"{\"ranking\":[\"D1\",\"D1\"]}"},"finish_reason":"stop"}]}"#,
        r#"{"choices":[{"message":{"content":"{\"ranking\":[\"D1\"]}"},"finish_reason":"stop"}]}"#,
    ] {
        let client =
            ranker(server(response, "200 OK")).with_request_profile(Some(RequestProfile {
                omit_schema_unique_items: true,
                omit_schema_array_bounds: true,
                ..RequestProfile::default()
            }));
        let result = client.execute("question", &schedule());
        assert!(!result.result.complete);
        assert!(result
            .result
            .reason
            .unwrap()
            .contains("every local ID exactly once"));
    }
}

#[test]
fn schema_failure_reports_only_recognized_provider_fields() {
    for (body, expected) in [
        (
            r#"{"error":{"message":"private text","code":"invalid_json_schema","param":"custom input"}}"#,
            "HTTP status 400; code=invalid_json_schema",
        ),
        (
            r#"{"error":{"message":"private text","code":"unsupported_parameter","param":"response_format"}}"#,
            "HTTP status 400; code=unsupported_parameter; param=response_format",
        ),
        (
            r#"{"error":{"message":"private text","code":"custom input","param":"custom input"}}"#,
            "HTTP status 400",
        ),
    ] {
        let result = ranker(server(body, "400 Bad Request")).rerank("question", &schedule());
        assert_eq!(
            result.reason.unwrap(),
            format!("ranking failed: {expected}")
        );
    }
}
