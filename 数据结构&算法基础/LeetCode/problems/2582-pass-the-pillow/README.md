# 2582. 递枕头

[力扣中国站原题](https://leetcode.cn/problems/pass-the-pillow/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

枕头从队首传到队尾再折返，求指定秒数后由几号人持有。

## 按走完的单程次数判断方向

把总时间除以一趟经过的相邻间隔数。商决定当前方向，余数是从对应端点走出的距离。

## 为什么成立

每完整经过 n 减一秒恰好到达另一端，方向翻转一次。偶数趟从一号正向计算，奇数趟从末号反向计算。

## Python 3 实现

```python
class Solution:
    def passThePillow(self, n, time):
        rounds, offset = divmod(time, n - 1)
        return n - offset if rounds % 2 else 1 + offset
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

整除时余数为零，持有人正是相应端点。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
