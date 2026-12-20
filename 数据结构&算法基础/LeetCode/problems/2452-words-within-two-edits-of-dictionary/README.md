# 2452. 距离字典两次编辑以内的单词

[力扣中国站原题](https://leetcode.cn/problems/words-within-two-edits-of-dictionary/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

每次编辑能修改一个字母，按原顺序找出至多编辑两次就能变成词典中某词的查询词。

## 遇到第三个不同位置就停止比较

逐个拿查询词和词典单词按位比较，出现第三处差异时提前失败。任一词典单词匹配就保留该查询并停止本轮搜索。

## 为什么成立

所有词等长，合法编辑只替换字符。每个不同位置至少需要一次替换，分别改正这些位置也恰好足够，因此差异数就是最短编辑次数。

## Python 3 实现

```python
class Solution:
    def twoEditWords(self, queries, dictionary):
        def close(a, b):
            mistakes = 0
            for x, y in zip(a, b):
                if x != y:
                    mistakes += 1
                    if mistakes > 2:
                        return False
            return True

        return [q for q in queries if any(close(q, w) for w in dictionary)]
```

时间为 O(qdL)，q 为查询数，d 为词典大小，L 为单词长度，辅助空间为 O(1)，不计输出。

## 边界与验证

完全相同的词零次编辑即可。相同查询出现多次要按输入次序逐次保留。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字典树 · 数组 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
