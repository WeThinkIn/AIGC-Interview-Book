# 2443. 反转之后的数字和

[力扣中国站原题](https://leetcode.cn/problems/sum-of-number-and-its-reverse/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

判断能否找到一个非负整数，使它和十进制反转后的值相加等于给定目标。

## 枚举不小于目标一半的原数

从目标整除二开始枚举到目标本身，计算候选数字反转后的值并检验和。

## 为什么成立

若某个解小于目标一半，它的反转数就大于一半。原数若有尾零，反转后位数会变少，不可能大于原数。因此这种情况下原数没有尾零，反转再反转仍是自身，两项可以交换，枚举较大的一项即可。

## Python 3 实现

```python
class Solution:
    def sumOfNumberAndReverse(self, num):
        for x in range(num // 2, num + 1):
            if x + int(str(x)[::-1]) == num:
                return True
        return False
```

时间为 O(n log(n+2))，n 为目标数，辅助空间为 O(log(n+2))。

## 边界与验证

目标为零时原数零有效。反转值允许有前导零，转为整数时会被去掉。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
