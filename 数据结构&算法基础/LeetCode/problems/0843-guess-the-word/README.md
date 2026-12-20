# 843. 猜猜这个单词

[力扣中国站原题](https://leetcode.cn/problems/guess-the-word/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

通过有限次猜测找出词表中的指定六字母单词，每次只能获知位置和字母都相同的个数。

## 按最坏情况下剩余的候选数选择下一问

预先计算词表中每一对单词的匹配数。把当前候选按某个猜测可能得到的分数分组，选择最大组最小的猜测，同分时优先选仍有可能正确的单词。

## 为什么成立

实际得分会唯一确定需要保留的分组，因此筛选不会排除正确单词。策略每轮尽量压小最坏剩余规模，g 为调用次数。

## Python 3 实现

```python
class Solution:
    def findSecretWord(self, words, master):
        n = len(words)
        matches = [[0] * n for _ in words]
        for i, w in enumerate(words):
            matches[i][i] = 6
            for j in range(i):
                matches[i][j] = matches[j][i] = sum(a == b for a, b in zip(w, words[j]))
        live = list(range(n))
        tried = set()
        while live:
            if len(live) <= 2:
                selected = live[0]
            else:
                best = (len(live) + 1, True)
                eligible = set(live)
                for i, row in enumerate(matches):
                    if i in tried:
                        continue
                    sizes = [0] * 7
                    for j in live:
                        sizes[row[j]] += 1
                    cost = (max(sizes), i not in eligible)
                    if cost < best:
                        best, selected = cost, i
            score = master.guess(words[selected])
            if score in (-1, 6):
                return
            tried.add(selected)
            live = [j for j in live if matches[selected][j] == score]
```

时间为 O((g+1)n²)，辅助空间为 O(n²)。

## 边界与验证

该选择是启发式策略，无法保证任意人造词表都能在给定次数内区分。回复六表示已经猜中，候选只剩一个时也要实际调用接口。

本地通过 2 组公开输入和 42 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

极小化极大 · 数组 · 数学 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
