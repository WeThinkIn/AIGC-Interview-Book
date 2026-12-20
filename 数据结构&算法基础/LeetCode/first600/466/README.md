# 466. 统计重复个数

困难 · 算法 · [原题](https://leetcode.cn/problems/count-the-repetitions/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../465/README.md) · [下一题](../467/README.md)

重复第一串若干次，从中保序选字符，求最多能得到多少份由第二串重复指定次数形成的完整字符串。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/count-the-repetitions/submissions/764050979/) | 49/49 | 1 ms | 72.73% | 19.3 MB | 22.73% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按整块扫描并跳过重复匹配状态

每遍读完第一串，记录第二串目前已匹配的前缀长度、已读块数和已完成的第二串数量。前缀长度再次相同时直接跳过剩下的整轮循环。

### 为什么成立

对同一未完成前缀，扫描下一块时的每一步匹配都确定，完成数量的增量也确定。因此两个相同状态之间的转移可重复应用。每次尽早匹配能留下最多可用字符。

时间复杂度为 `O(|s₁|·|s₂|)`，辅助空间为 `O(|s₁|+|s₂|)`。

### 边界条件

记录初始空前缀以识别从开头就循环的情况。最后只计算完整的重复组，舍去不足一组的部分。

### Python 3

```python
class Solution:
    def getMaxRepetitions(self, s1, n1, s2, n2):
        if not set(s2) <= set(s1):
            return 0
        seen = {0: (0, 0)}
        j = done = blocks = 0
        while blocks < n1:
            for c in s1:
                if c == s2[j]:
                    j += 1
                    if j == len(s2):
                        done += 1
                        j = 0
            blocks += 1
            if j in seen:
                old, matched = seen[j]
                cycles = (n1 - blocks) // (blocks - old)
                blocks += cycles * (blocks - old)
                done += cycles * (done - matched)
            else:
                seen[j] = (blocks, done)
        return done // n2
```

## C++ 与 Java 的实现细节

每读完一段 s1，记录下一次需要匹配的 s2 位置及已经完成的次数。相同位置再次出现就能整批跳过重复周期，剩下不足一个周期的部分继续逐字符匹配。两串长度为 m、n 时，时间 O(mn)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    int getMaxRepetitions(string s1, int n1, string s2, int n2) {
        int m = s2.size(), i = 0, done = 0, pos = 0;
        vector<int> first(m, -1), blocks(m);
        while (i < n1) {
            if (first[pos] != -1) {
                int period = i - first[pos], gain = done - blocks[pos], cycles = (n1 - i) / period;
                i += period * cycles;
                done += gain * cycles;
                if (i == n1) break;
            } else {
                first[pos] = i;
                blocks[pos] = done;
            }
            for (char c : s1)
                if (c == s2[pos] && ++pos == m) {
                    done++;
                    pos = 0;
                }
            i++;
        }
        return done / n2;
    }
};
```

### Java

```java
class Solution {
    public int getMaxRepetitions(String s1, int n1, String s2, int n2) {
        int m = s2.length(), i = 0, done = 0, pos = 0;
        int[] first = new int[m], blocks = new int[m];
        Arrays.fill(first, -1);
        while (i < n1) {
            if (first[pos] != -1) {
                int period = i - first[pos], gain = done - blocks[pos], cycles = (n1 - i) / period;
                i += period * cycles;
                done += gain * cycles;
                if (i == n1) break;
            } else {
                first[pos] = i;
                blocks[pos] = done;
            }
            for (int j = 0; j < s1.length(); j++)
                if (s1.charAt(j) == s2.charAt(pos) && ++pos == m) {
                    done++;
                    pos = 0;
                }
            i++;
        }
        return done / n2;
    }
}
```

## 本地复核

Python 3 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
