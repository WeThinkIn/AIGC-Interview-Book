# 2591. 将钱分给最多的儿童

[力扣中国站原题](https://leetcode.cn/problems/distribute-money-to-maximum-children/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

分完所有钱，每人至少一元且不能恰为四元，最大化正好得到八元的儿童数。

## 先满足每人一元，再校正最后一人的金额

先每人分一元，再按每七元补足一个八元。检查是否人人八元仍有余款，或只剩一人且他会得到四元。

## 为什么成立

每个八元名额至少消耗七元余款，给出了上界。两种例外都须让出一个名额，前者把余款集中给一人，后者可把十二元分成五元和七元。其他情况下余款可以合法分给未满八元的人。

## Python 3 实现

```python
class Solution:
    def distMoney(self, money, children):
        if money < children:
            return -1
        extra = money - children
        full = min(extra // 7, children)
        left = extra - 7 * full
        if full == children and left:
            return full - 1
        if full == children - 1 and left == 3:
            return full - 1
        return full
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

钱少于人数时无解。若至少还有两个人且余三元，将余款拆成一元和两元。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
