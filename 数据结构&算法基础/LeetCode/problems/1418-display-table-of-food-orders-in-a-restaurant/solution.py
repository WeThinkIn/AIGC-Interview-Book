from collections import Counter, defaultdict


class Solution:
    def displayTable(self, orders):
        tables = defaultdict(Counter)
        foods = set()
        for _, table, item in orders:
            tables[table][item] += 1
            foods.add(item)
        names = sorted(foods)
        result = [["Table"] + names]
        for table in sorted(tables, key=int):
            result.append([table] + [str(tables[table][x]) for x in names])
        return result
