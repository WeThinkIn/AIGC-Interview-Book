WITH ranked AS (
    SELECT id, company, salary,
           ROW_NUMBER() OVER (PARTITION BY company ORDER BY salary, id) AS pos,
           COUNT(*) OVER (PARTITION BY company) AS size
    FROM Employee
)
SELECT id, company, salary
FROM ranked
WHERE pos BETWEEN (size + 1) / 2 AND (size + 2) / 2;
