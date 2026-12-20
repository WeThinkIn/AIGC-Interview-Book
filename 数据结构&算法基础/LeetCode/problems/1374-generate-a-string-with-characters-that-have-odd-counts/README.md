# 1374. 生成每种字符都是奇数个的字符串

[力扣中国站原题](https://leetcode.cn/problems/generate-a-string-with-characters-that-have-odd-counts/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

构造长度为 n 的字符串，使每个实际出现的字符次数都为奇数。

## 根据总长度的奇偶性决定是否引入第二种字符

长度为奇数时只用同一个字母，偶数时先放 n−1 个相同字母，最后放一个不同字母。

## 为什么成立

奇数本身符合要求。正偶数可以分解成 n−1 和一这两个正奇数，分别分配给不同字母即可。

## Python 3 实现

```python
class Solution:
    def generateTheString(self, n):
        return "a" * n if n % 2 else "a" * (n - 1) + "b"
```

时间为 O(n)，辅助空间为 O(n) 拼接缓冲。

## 边界与验证

只有出现过的字符需要检查次数。n 为一时单个字母本身就是答案。

本地通过 3 组公开输入和 42 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
