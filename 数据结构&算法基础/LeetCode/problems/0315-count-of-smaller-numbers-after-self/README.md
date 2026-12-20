# 315. 计算右侧小于当前元素的个数

[力扣中国站原题](https://leetcode.cn/problems/count-of-smaller-numbers-after-self/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/count-of-smaller-numbers-after-self/submissions/764044360/)已核对 66/66 个用例。运行时间 561 ms，击败 **97.49%**，内存 36.7 MB，击败 81.82%。 [查看同语言对比](../../官方判题.md)

对每个下标统计其右侧严格小于当前值的元素个数。

## 从右往左统计排名前缀

将不同数值升序压缩为从一开始的排名，倒序扫描，用树状数组累计已经遇到的排名频数。每次查询当前排名之前的总数再加入当前值。

## 为什么成立

扫描位置 i 时树中恰好保存右侧元素。离散化保留严格大小关系，因此比当前排名低的前缀频数就是所需答案。

## Python 3 实现

```python
class Solution:
    def countSmaller(self, nums):
        ordered = sorted(set(nums))
        rank = {v: i for i, v in enumerate(ordered, 1)}
        bit = [0] * (len(ordered) + 1)
        ans = [0] * len(nums)
        for i in range(len(nums) - 1, -1, -1):
            p = rank[nums[i]]
            j = p - 1
            total = 0
            while j:
                total += bit[j]
                j -= j & -j
            ans[i] = total
            while p < len(bit):
                bit[p] += 1
                p += p & -p
        return ans
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

相同值使用同一排名。查询上界须为当前排名减一。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树状数组 · 线段树 · 数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
