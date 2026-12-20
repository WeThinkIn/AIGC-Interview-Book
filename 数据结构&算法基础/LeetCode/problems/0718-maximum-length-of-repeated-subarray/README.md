# 718. 最长重复子数组

[力扣中国站原题](https://leetcode.cn/problems/maximum-length-of-repeated-subarray/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/maximum-length-of-repeated-subarray/submissions/764154899/)已核对 55/55 个用例。运行时间 13 ms，击败 **99.93%**，内存 19.7 MB，击败 87.91%。 [查看同语言对比](../../官方判题.md)

求两个整数数组中最长公共连续子数组的长度。

## 用后缀自动机扫描公共连续片段

给短数组建后缀自动机。按末尾可出现的位置集合合并子串，必要时复制状态以拆开不同长度的后缀。扫描长数组时，若当前值不能接上就沿后缀链接缩短。

## 为什么成立

从起点沿转移能读出的序列恰是短数组的连续片段。后缀链接指向下一类较短后缀，逐次回退后首次可延长的就是当前结尾的最长匹配。每次成功读入只增长一，回退总次数也受输入长度限制。

## Python 3 实现

```python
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
```

时间为 O(m+n) 期望，按题设固定值域，辅助空间为 O(min(m,n))。

## 边界与验证

失配时要同步更新已匹配的长度。若根节点都没有对应转移，就把长度归零。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 二分查找 · 动态规划 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
