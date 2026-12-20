# 1662. 检查两个字符串数组是否相等

[力扣中国站原题](https://leetcode.cn/problems/check-if-two-string-arrays-are-equivalent/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

判断两组字符串分别顺序连接后是否完全相同。

## 同步遍历展开后的字符流

各用一个惰性迭代器依次读取所有字符，配对比较并在首个差异处停止。

## 为什么成立

拼接不会改变字符的先后次序，逐项相等且两侧同时结束就等价于结果串相同。较短一侧会用空标记填充，保证额外字符也会被发现。

## Python 3 实现

```python
from itertools import chain, zip_longest


class Solution:
    def arrayStringsAreEqual(self, word1, word2):
        return all(
            x == y
            for x, y in zip_longest(
                chain.from_iterable(word1), chain.from_iterable(word2)
            )
        )
```

时间为 O(m+n)，m 和 n 为总字符数，辅助空间为 O(1)。

## 边界与验证

单词之间的分界可以不同。不能用提前停在较短一端的普通配对遍历忽略尾部。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
