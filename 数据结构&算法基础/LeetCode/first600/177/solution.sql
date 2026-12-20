CREATE OR REPLACE FUNCTION NthHighestSalary(N INT)
RETURNS TABLE (Salary INT) AS $$
BEGIN
  RETURN QUERY
  SELECT (SELECT DISTINCT e.salary
          FROM Employee AS e
          WHERE N > 0 AND e.salary IS NOT NULL
          ORDER BY e.salary DESC
          LIMIT 1 OFFSET GREATEST(N - 1, 0));
END;
$$ LANGUAGE plpgsql;
