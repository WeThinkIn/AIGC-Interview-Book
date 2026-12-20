SELECT DISTINCT num AS "ConsecutiveNums"
FROM (
    SELECT num, LAG(num) OVER w AS before, LEAD(num) OVER w AS after
    FROM Logs
    WINDOW w AS (ORDER BY id)
) AS t
WHERE num = before AND num = after;
