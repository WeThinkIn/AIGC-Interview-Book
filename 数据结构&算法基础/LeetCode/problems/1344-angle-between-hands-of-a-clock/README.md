# 1344. 时钟指针的夹角

[力扣中国站原题](https://leetcode.cn/problems/angle-between-hands-of-a-clock/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

计算给定时间下时针和分针之间不超过一百八十度的较小夹角。

## 同时考虑时针随分钟移动的角度

以十二点方向为零。每过一分钟，分针前进六度，时针前进半度，所以相对角度每分钟改变五点五度。

## 为什么成立

时针整点位置是小时数乘三十度。两针方向差的绝对值对应其中一个圆弧，另一圆弧为三百六十度减去这个值，取较小者即可。

## Python 3 实现

```python
class Solution:
    def angleClock(self, hour, minutes):
        difference = abs((hour % 12) * 30 - 5.5 * minutes)
        return min(difference, 360 - difference)
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

十二点按零点处理。不能忽略分钟对时针位置的影响，三点十五分两针仍相差七点五度。

本地通过 3 组公开输入和 42 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
