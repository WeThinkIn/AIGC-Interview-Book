from heapq import nsmallest


class Solution:
    def topStudents(self, positive_feedback, negative_feedback, report, student_id, k):
        weight = dict.fromkeys(positive_feedback, 3)
        weight.update(dict.fromkeys(negative_feedback, -1))

        def key(i):
            return (-sum(weight.get(w, 0) for w in report[i].split()), student_id[i])

        return [student_id[i] for i in nsmallest(k, range(len(report)), key=key)]
