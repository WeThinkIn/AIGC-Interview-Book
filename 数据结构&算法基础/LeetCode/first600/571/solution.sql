WITH blocks AS (
    SELECT num, frequency,
           SUM(frequency) OVER (ORDER BY num) AS hi,
           SUM(frequency) OVER () AS total
    FROM Numbers
    WHERE frequency > 0
)
SELECT ROUND(AVG(num), 1) AS median
FROM blocks
WHERE hi >= (total + 1) / 2
  AND hi - frequency < (total + 2) / 2;
