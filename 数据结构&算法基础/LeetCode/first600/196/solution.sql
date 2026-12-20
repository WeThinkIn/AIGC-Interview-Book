DELETE FROM Person AS p
USING Person AS earlier
WHERE earlier.email = p.email AND earlier.id < p.id;
