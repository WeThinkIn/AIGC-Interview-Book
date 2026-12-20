# 953. 验证外星语词典

[力扣中国站原题](https://leetcode.cn/problems/verifying-an-alien-dictionary/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

按一份自定义字母表判断给出的词序列是否已排序。

## 按给定字母表比较相邻单词

用字典把字母映射到名次。逐对检查相邻单词，遇到首个不同的字母就可以决定顺序。若全部对应字符相同，较短的词必须排在前面。

## 为什么成立

字典序满足传递性，因此所有相邻词有序，就能保证整个序列有序。

## Python 3 实现

```python
class Solution:
    def isAlienSorted(self, words, order):
        rank = {c: i for i, c in enumerate(order)}
        for i in range(1, len(words)):
            a, b = words[i - 1], words[i]
            for x, y in zip(a, b):
                if x != y:
                    if rank[x] > rank[y]:
                        return False
                    break
            else:
                if len(a) > len(b):
                    return False
        return True
```

时间为 O(S+σ)，辅助空间为 O(σ)。

## 边界与验证

当后一个词是前一个词的严格前缀时必须拒绝。S 为总字符数，σ 为字母表大小。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
