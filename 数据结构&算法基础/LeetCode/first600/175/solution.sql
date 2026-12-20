SELECT p.firstName AS "firstName", p.lastName AS "lastName", a.city, a.state
FROM Person AS p
LEFT JOIN Address AS a ON a.personId = p.personId;
