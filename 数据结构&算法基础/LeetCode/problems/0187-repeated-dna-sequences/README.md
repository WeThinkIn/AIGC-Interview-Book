# 187. 重复的DNA序列

[力扣中国站原题](https://leetcode.cn/problems/repeated-dna-sequences/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0101-0200.md)

本次实测优先选用[主实现](solution.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/repeated-dna-sequences/submissions/764039282/)已核对 505/505 个用例。运行时间 772 ms，击败 **93.03%**，内存 32.6 MB，击败 83.33%。 [查看同语言对比](../../官方判题.md)

找出在 DNA 字符串里出现至少两次的全部长度为十的子串。

## 固定长度窗口配合两级去重

逐个枚举起点。新片段加入已见集合，旧片段加入重复集合。窗口固定为十个字符，提取和计算哈希的代价有常数上界。

## 为什么成立

任一片段第二次出现时必已在第一个集合中，因此会进入答案。第二个集合保证出现更多次也只返回一份。

## Python 3 实现

```python
class Solution:
    def findRepeatedDnaSequences(self, s):
        seen, repeated = set(), set()
        for i in range(len(s) - 9):
            word = s[i : i + 10]
            if word in seen:
                repeated.add(word)
            else:
                seen.add(word)
        return list(repeated)
```

时间为 O(n)，辅助空间为 O(min(n,4¹⁰))。

## 对照实现 · 计数后筛出重复窗口

只构造长度为十的窗口，用一个频次表累计次数，最后一次性筛选。

每个起点唯一对应一个片段出现位置，统计会包括交叠窗口。表键互异，次数大于一的键正好是所有答案。

时间为 O(n) 期望，辅助空间为 O(min(n, 4¹⁰))。字符串不足十位时没有任何窗口。频次表保存了精确次数，代价是需要再遍历一次不同片段。

```python
from collections import Counter


class Solution:
    def findRepeatedDnaSequences(self, s):
        counts = Counter(s[i : i + 10] for i in range(len(s) - 9))
        return [word for word, count in counts.items() if count > 1]
```

## 边界与验证

允许窗口重叠。长度不足十时无需单独特判。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算 · 哈希表 · 字符串 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
