# 2546. 执行逐位运算使字符串相等

[力扣中国站原题](https://leetcode.cn/problems/apply-bitwise-operations-to-make-strings-equal/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

每次用两个位置的按位或与异或替换原值，判断能否变为目标二进制串。

## 判断是否存在可保留的一位一

检查两个串是否同时含有一，或同时全为零。

## 为什么成立

全零无法改变，最后一个一也无法消失。只要有一，就能把零和一变成两个一，先补出目标中需要保留的一。再以该位为第一个位置，与每个多余的一组合，将后者清零。

## Python 3 实现

```python
class Solution:
    def makeStringsEqual(self, s, target):
        return ("1" in s) == ("1" in target)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

仅有一个一且其位置需要改变时，先在新位置补一，再清旧位置。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
