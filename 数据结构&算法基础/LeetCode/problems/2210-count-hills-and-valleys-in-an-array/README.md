# 2210. 统计数组中峰和谷的数量

[力扣中国站原题](https://leetcode.cn/problems/count-hills-and-valleys-in-an-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

连续的相同数字视为一个平台，统计两侧都更低的峰和两侧都更高的谷。

## 跳过相等邻居，统计升降方向变化

只在读到不同值时更新上次变化量。若新变化量和上次异号，就为两段之间的平台计数一次。

## 为什么成立

删去平台中的重复位置不改变其左右最近的不同邻居。压缩后峰或谷恰好对应相邻两次非零差的符号发生变化。

## Python 3 实现

```python
class Solution:
    def countHillValley(self, nums):
        prev = nums[0]
        trend = ans = 0
        for x in nums:
            if x == prev:
                continue
            if trend * (x - prev) < 0:
                ans += 1
            trend = x - prev
            prev = x
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

首段没有左邻居，故初始变化量置零。尾段没有新的方向变化，不计数。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
