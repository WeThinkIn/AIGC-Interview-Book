class Solution:
    def mergeArrays(self, nums1, nums2):
        ans = []
        i = j = 0
        while i < len(nums1) and j < len(nums2):
            a, x = nums1[i]
            b, y = nums2[j]
            if a == b:
                ans.append([a, x + y])
                i += 1
                j += 1
            elif a < b:
                ans.append(nums1[i])
                i += 1
            else:
                ans.append(nums2[j])
                j += 1
        while i < len(nums1):
            ans.append(nums1[i])
            i += 1
        while j < len(nums2):
            ans.append(nums2[j])
            j += 1
        return ans
