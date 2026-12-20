WITH marked AS (
    SELECT tiv_2016, COUNT(*) OVER (PARTITION BY tiv_2015) AS same_amount,
           COUNT(*) OVER (PARTITION BY lat, lon) AS same_place
    FROM Insurance
)
SELECT ROUND(SUM(tiv_2016::numeric), 2) AS tiv_2016
FROM marked
WHERE same_amount > 1 AND same_place = 1;
