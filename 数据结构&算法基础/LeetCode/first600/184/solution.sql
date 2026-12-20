WITH highest AS (
    SELECT departmentId, MAX(salary) AS top_pay
    FROM Employee
    GROUP BY departmentId
)
SELECT d.name AS "Department", e.name AS "Employee", e.salary AS "Salary"
FROM highest AS h
JOIN Employee AS e ON e.departmentId = h.departmentId AND e.salary = h.top_pay
JOIN Department AS d ON d.id = h.departmentId;
