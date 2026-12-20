from operator import itemgetter


class Solution:
    def sortTheStudents(self, score, k):
        score.sort(key=itemgetter(k), reverse=True)
        return score
