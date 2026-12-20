from heapq import heappush, heapreplace


class Solution:
    def maxScore(self, nums1, nums2, k):
        heap = []
        total = ans = 0
        for b, a in sorted(zip(nums2, nums1), reverse=True):
            if len(heap) < k:
                heappush(heap, a)
                total += a
            elif a > heap[0]:
                total += a - heapreplace(heap, a)
            if len(heap) == k:
                ans = max(ans, b * total)
        return ans
