WITH sent AS (
    SELECT COUNT(DISTINCT (sender_id, send_to_id)) AS n
    FROM FriendRequest
), accepted AS (
    SELECT COUNT(DISTINCT (requester_id, accepter_id)) AS n
    FROM RequestAccepted
)
SELECT COALESCE(ROUND(accepted.n::numeric / NULLIF(sent.n, 0), 2), 0) AS accept_rate
FROM sent CROSS JOIN accepted;
