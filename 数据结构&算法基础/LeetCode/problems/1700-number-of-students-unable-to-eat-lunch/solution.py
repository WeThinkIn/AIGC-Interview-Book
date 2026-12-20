class Solution:
    def countStudents(self, students, sandwiches):
        counts = [students.count(0), students.count(1)]
        for i, s in enumerate(sandwiches):
            if counts[s] == 0:
                return len(students) - i
            counts[s] -= 1
        return 0
