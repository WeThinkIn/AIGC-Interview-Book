# 2224. 转化时间需要的最少操作数

[力扣中国站原题](https://leetcode.cn/problems/minimum-number-of-operations-to-convert-time/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

每次可增加一、五、十五或六十分钟，求把当前时间调到目标时间的最少次数。

## 用较大的时间步长依次整除

把两个时刻换算成从零点开始的分钟数。对差值按六十、十五、五、一依次整除，并累计各轮的商。

## 为什么成立

每个较大的步长都是下一个较小步长的整数倍。任何能凑成较大步长的多次小操作都可合为一次，因此最优解必可从最大步长开始取满。

## Python 3 实现

```python
class Solution:
    def convertTime(self, current, correct):
        def minutes(s):
            return int(s[:2]) * 60 + int(s[3:])

        left = minutes(correct) - minutes(current)
        steps = 0
        for size in (60, 15, 5, 1):
            count, left = divmod(left, size)
            steps += count
        return steps
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

两个时刻相同时答案为零。题面保证目标不早于当前，无需跨日。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
