# 1323. 6 和 9 组成的最大数字

[力扣中国站原题](https://leetcode.cn/problems/maximum-69-number/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

给出只包含数字六和九的正整数，最多改变一位，使结果最大。

## 将最高位的六改成九

把数字转为字符串，只替换从左到右第一次出现的六，再转回整数。

## 为什么成立

把九换成六只会减小数值。将六变成九能增加三倍的对应位权，因此应选权重最大的那一位。d 为位数。

## Python 3 实现

```python
class Solution:
    def maximum69Number(self, num):
        return int(str(num).replace("6", "9", 1))
```

时间为 O(d)，辅助空间为 O(d)。

## 边界与验证

数字原本全部为九时可以一次都不修改。replace 的次数参数必须设为一。

本地通过 3 组公开输入和 42 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
