WITH first_day AS (
    SELECT player_id, MIN(event_date) AS first_login
    FROM Activity
    GROUP BY player_id
)
SELECT ROUND(COUNT(a.player_id)::numeric / NULLIF(COUNT(*), 0), 2) AS fraction
FROM first_day AS f
LEFT JOIN Activity AS a
    ON a.player_id = f.player_id AND a.event_date = f.first_login + 1;
