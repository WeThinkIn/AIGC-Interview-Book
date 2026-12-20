from heapq import heapify, heappop, heappush


class Solution:
    def kSmallestPairs(self, nums1, nums2, k):
        if not nums1 or not nums2:
            return []
        swap = len(nums1) > len(nums2)
        a, b = (nums2, nums1) if swap else (nums1, nums2)
        heap = [(a[i] + b[0], i, 0) for i in range(min(k, len(a)))]
        heapify(heap)
        result = []
        while heap and len(result) < k:
            _, i, j = heappop(heap)
            result.append([b[j], a[i]] if swap else [a[i], b[j]])
            if j + 1 < len(b):
                heappush(heap, (a[i] + b[j + 1], i, j + 1))
        return result
