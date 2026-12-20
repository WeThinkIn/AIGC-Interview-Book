# 1921. 消灭怪物的最大数量

[力扣中国站原题](https://leetcode.cn/problems/eliminate-maximum-number-of-monsters/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

游戏中每个目标都必须在到达前处理，从时刻零起每分钟可处理一个，求失败前最多处理多少个。

## 按最后可用整数时刻统计任务数量

把每个目标的最后合法时刻算为 (距离−1) 整除速度。按时刻统计必须完成的累计数量，寻找第一次超过可用时间槽数的位置。

## 为什么成立

到时刻 t 为止共有 t+1 个时间槽，若到期数超过它就无法继续。按到期时间先后安排，在首次超额以前每一步都能满足更早的限制，因此可完成数量正好达到这一上界。

## Python 3 实现

```python
class Solution:
    def eliminateMaximum(self, dist, speed):
        n = len(dist)
        due = [0] * n
        for d, v in zip(dist, speed):
            latest = (d - 1) // v
            if latest < n:
                due[latest] += 1
        count = 0
        for t, x in enumerate(due):
            count += x
            if count > t + 1:
                return t + 1
        return n
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

恰好在整数时刻到达也算过期。最后合法时刻不小于 n 的任务无需加入计数。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
