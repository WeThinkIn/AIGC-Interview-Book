# 1425. 带限制的子序列和

[力扣中国站原题](https://leetcode.cn/problems/constrained-subsequence-sum/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

求相邻所选下标之差不超过 k 的非空子序列最大和。

## 单调队列维护可接续的最大正收益

计算每个位置作为结尾的最大和，只接上前 k 项中最大的正收益。队列保存按位置递增、收益递减的候选。

## 为什么成立

较晚且收益更大的候选在后续窗口中更晚失效，旧候选可以淘汰。非正收益不如从当前项重新开始。每个候选至多入队和出队一次。

## Python 3 实现

```python
from collections import deque


class Solution:
    def constrainedSubsetSum(self, nums, k):
        q = deque()
        ans = nums[0]
        for i, x in enumerate(nums):
            if q and i - q[0][0] > k:
                q.popleft()
            value = x + (q[0][1] if q else 0)
            ans = max(ans, value)
            if value > 0:
                while q and q[-1][1] <= value:
                    q.pop()
                q.append((i, value))
        return ans
```

时间为 O(n)，辅助空间为 O(k)。

## 边界与验证

所有元素为负时也必须选一项，答案应从首个输入值开始维护。距离恰为 k 时仍可连接。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

队列 · 数组 · 动态规划 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
