from heapq import heapify, heapreplace


class Solution:
    def isPossible(self, target):
        if len(target) == 1:
            return target[0] == 1
        s = sum(target)
        heap = [-x for x in target]
        heapify(heap)
        while heap[0] < -1:
            largest = -heap[0]
            rest = s - largest
            if rest == 1:
                return True
            if largest <= rest:
                return False
            x = largest % rest
            if not x:
                return False
            heapreplace(heap, -x)
            s = rest + x
        return True
