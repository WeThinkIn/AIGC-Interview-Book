class Solution:
    def getImportance(self, employees, id):
        staff = {e.id: e for e in employees}
        stack = [id]
        total = 0
        while stack:
            person = staff[stack.pop()]
            total += person.importance
            stack.extend(person.subordinates)
        return total
