WITH ranked AS (
    SELECT name, departmentId, salary,
           DENSE_RANK() OVER (PARTITION BY departmentId ORDER BY salary DESC) AS pos
    FROM Employee
)
SELECT d.name AS "Department", e.name AS "Employee", e.salary AS "Salary"
FROM ranked AS e
JOIN Department AS d ON d.id = e.departmentId
WHERE e.pos <= 3;
