# 4134. K 步数组模拟

[力扣中国站原题](https://leetcode.cn/problems/k-step-array-simulation/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/4101-4200.md)

每轮同时检查左右邻居，按给定的不等式对当前项做加减，求 k 轮后的数组。

## 保存左邻居的旧值

先复制一份作为返回数组。每轮从左向右更新，左边的元素已经改过，所以用 previous 保存它原来的值。当前位置和右邻居仍是本轮开始时的数值。

## 为什么成立

算完第 i 项后，把未修改的 current 存入 previous。下一项所需的三个值仍然来自同一轮，因此这次扫描和先算出整行再统一替换等价。

## Python 3 实现

```python
class Solution:
    def simulateArray(self, nums: list[int], k: int) -> list[int]:
        a = nums.copy()
        for _ in range(k):
            previous = a[0]
            for i, current in enumerate(a):
                increase = i > 0 and current > previous
                decrease = i + 1 < len(a) and current <= a[i + 1]
                a[i] = current + increase - decrease
                previous = current
        return a
```

时间为 O(nk)，辅助空间为 O(1)，不含返回数组。

## 边界与验证

[1, 1] 执行一步应得到 [0, 1]。若直接读取改过的左邻居，第二个 1 会被错误地加到 2。

本地通过 2 组公开输入和 300 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)



[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
