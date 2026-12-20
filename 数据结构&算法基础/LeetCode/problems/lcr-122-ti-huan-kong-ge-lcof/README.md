# LCR 122. 路径加密

[力扣中国站原题](https://leetcode.cn/problems/ti-huan-kong-ge-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

把路径中的每个点号替换成一个空格，保留其余字符。

## 逐字符替换路径分隔符

用字符串的字面替换操作扫描路径，匹配一个点号就写入一个空格。

## 为什么成立

输入输出一一对应，每个位置只由该处字符决定。一次线性扫描已经覆盖所有需要修改的位置。

## Python 3 实现

```python
class Solution:
    def pathEncryption(self, path):
        return path.replace(".", " ")
```

时间为 O(n)，辅助空间为 O(1) 不含结果。

## 边界与验证

相邻的分隔符要产生同样数量的空格，首尾也不能省略。

本地通过 1 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
