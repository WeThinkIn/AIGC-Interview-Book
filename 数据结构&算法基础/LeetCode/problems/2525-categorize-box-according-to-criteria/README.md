# 2525. 根据规则将箱子分类

[力扣中国站原题](https://leetcode.cn/problems/categorize-box-according-to-criteria/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

按箱子的尺寸、体积和质量判定体型大、质量重、两者皆是或两者皆非。

## 将体积规则和质量规则分别编码

先检查最长边和体积是否至少有一个达到大件门槛，再单独检查质量门槛。用两项布尔结果分别作为低位和高位选择分类。

## 为什么成立

大件和重件是两个独立条件，共有四种组合。布尔结果编码后从零到三一一对应四类，能直接查到要求的字符串。

## Python 3 实现

```python
class Solution:
    def categorizeBox(self, length, width, height, mass):
        large = max(length, width, height) >= 10000 or length * width * height >= 10**9
        heavy = mass >= 100
        return ("Neither", "Bulky", "Heavy", "Both")[int(large) + 2 * heavy]
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

尺寸、体积或质量恰好等于相应门槛时要算作满足。质量不参与体积乘积。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
