# 433. 最小基因变化

中等 · 算法 · [原题](https://leetcode.cn/problems/minimum-genetic-mutation/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../432/README.md) · [下一题](../434/README.md)

每一步只允许改变字符串的一个位置，且新串必须在候选集合内，求到达目标的最少步数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/minimum-genetic-mutation/submissions/764049247/) | 20/20 | 0 ms | 100.00% | 19.2 MB | 44.12% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 在限定字符串集合里逐层查找最短路

按距离分层搜索。队列弹出一个串后枚举每个位置的其余字符，若得到的串还在未访问集合中就移除并入队。

### 为什么成立

所有合法变化都对应图中一条等权边。广度优先搜索保证首次访问节点时的步数最少，首次命中目标即可返回。

时间复杂度为 `O(nL²)，L 为字符串长度，n 为候选数加一`，辅助空间为 `O(nL)`。

### 边界条件

起点可以不在候选表中。若两串相同返回零，否则终点未列入候选表时不可达。

### Python 3

```python
from collections import deque


class Solution:
    def minMutation(self, startGene, endGene, bank):
        if startGene == endGene:
            return 0
        remaining = set(bank)
        if endGene not in remaining:
            return -1
        remaining.discard(startGene)
        queue = deque([(startGene, 0)])
        while queue:
            word, dist = queue.popleft()
            for i in range(len(word)):
                prefix, suffix = word[:i], word[i + 1 :]
                for c in "ACGT":
                    if c == word[i]:
                        continue
                    other = prefix + c + suffix
                    if other == endGene:
                        return dist + 1
                    if other in remaining:
                        remaining.remove(other)
                        queue.append((other, dist + 1))
        return -1
```

## C++ 与 Java 的实现细节

每个合法基因是一点，相差一个位置的基因间连边。逐层搜索，首次访问目标时就是最少突变次数。基因长度固定时，直接扫描基因库耗时 O(B²)，空间 O(B)，B 为库大小。

### C++

```cpp
class Solution {
public:
    int minMutation(string startGene, string endGene, vector<string>& bank) {
        if (startGene == endGene) return 0;
        queue<string> q;
        q.push(startGene);
        vector<char> seen(bank.size());
        for (int d = 1; !q.empty(); d++) {
            int count = q.size();
            while (count--) {
                string s = q.front();
                q.pop();
                for (int i = 0; i < bank.size(); i++) {
                    if (seen[i]) continue;
                    int diff = 0;
                    for (int j = 0; j < s.size() && diff <= 1; j++)
                        diff += s[j] != bank[i][j];
                    if (diff != 1) continue;
                    if (bank[i] == endGene) return d;
                    seen[i] = 1;
                    q.push(bank[i]);
                }
            }
        }
        return -1;
    }
};
```

### Java

```java
class Solution {
    public int minMutation(String startGene, String endGene, String[] bank) {
        if (startGene.equals(endGene)) return 0;
        Deque<String> q = new ArrayDeque<>();
        q.add(startGene);
        boolean[] seen = new boolean[bank.length];
        for (int d = 1; !q.isEmpty(); d++) {
            int count = q.size();
            while (count-- > 0) {
                String s = q.remove();
                for (int i = 0; i < bank.length; i++) {
                    if (seen[i]) continue;
                    int diff = 0;
                    for (int j = 0; j < s.length() && diff <= 1; j++)
                        if (s.charAt(j) != bank[i].charAt(j)) diff++;
                    if (diff != 1) continue;
                    if (bank[i].equals(endGene)) return d;
                    seen[i] = true;
                    q.add(bank[i]);
                }
            }
        }
        return -1;
    }
}
```

## 本地复核

Python 3 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
