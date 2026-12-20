class Solution:
    def findLength(self, nums1, nums2):
        if len(nums1) > len(nums2):
            nums1, nums2 = nums2, nums1
        edge = [{}]
        length = [0]
        link = [-1]
        last = 0
        for x in nums1:
            cur = len(edge)
            edge.append({})
            length.append(length[last] + 1)
            link.append(0)
            p = last
            while p >= 0 and x not in edge[p]:
                edge[p][x] = cur
                p = link[p]
            if p >= 0:
                q = edge[p][x]
                if length[p] + 1 == length[q]:
                    link[cur] = q
                else:
                    clone = len(edge)
                    edge.append(edge[q].copy())
                    length.append(length[p] + 1)
                    link.append(link[q])
                    while p >= 0 and edge[p].get(x) == q:
                        edge[p][x] = clone
                        p = link[p]
                    link[q] = link[cur] = clone
            last = cur
        state = matched = best = 0
        for x in nums2:
            while state and x not in edge[state]:
                state = link[state]
                matched = length[state]
            if x in edge[state]:
                state = edge[state][x]
                matched += 1
                if matched > best:
                    best = matched
            else:
                matched = 0
        return best
