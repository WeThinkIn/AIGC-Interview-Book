# 299. 猜数字游戏

中等 · 算法 · [原题](https://leetcode.cn/problems/bulls-and-cows/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../298/README.md) · [下一题](../300/README.md)

根据秘密数字和猜测，返回位置正确与仅数字正确的数量。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/bulls-and-cows/submissions/764043813/) | 152/152 | 1 ms | 96.37% | 19.3 MB | 15.03% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 由多重集交集扣除同位匹配

逐位统计相等的位置，再按每个数字在两串中出现次数的较小值求总匹配数。总匹配减去位置正确的数量，就是仅数字正确的数量。

### 为什么成立

对任一数字，先配掉位置相等的部分会使两边频数同时减少相同数量。剩余可配数等于原较小频数减去同位匹配数。

时间复杂度为 `O(n)`，辅助空间为 `O(1)，十个数字`。

### 边界条件

同一数字可能出现多次，使用普通集合会低估可匹配的数量。

### Python 3

```python
from collections import Counter


class Solution:
    def getHint(self, secret, guess):
        same = sum(a == b for a, b in zip(secret, guess))
        matched = sum((Counter(secret) & Counter(guess)).values())
        return f"{same}A{matched - same}B"
```

## C++ 与 Java 的实现细节

同位命中立即结算，其余数字以正负差额表示尚未配对的次数。差额向零移动时计一次异位命中。时间 O(n)，固定数字表占 O(1) 空间。

### C++

```cpp
class Solution {
public:
    string getHint(string secret, string guess) {
        int bulls = 0, cows = 0;
        int diff[10] = {};
        for (int i = 0; i < secret.size(); i++) {
            int a = secret[i] - '0', b = guess[i] - '0';
            if (a == b) {
                bulls++;
                continue;
            }
            if (diff[a]++ < 0) cows++;
            if (diff[b]-- > 0) cows++;
        }
        return to_string(bulls) + "A" + to_string(cows) + "B";
    }
};
```

### Java

```java
class Solution {
    public String getHint(String secret, String guess) {
        int bulls = 0, cows = 0;
        int[] diff = new int[10];
        for (int i = 0; i < secret.length(); i++) {
            int a = secret.charAt(i) - '0', b = guess.charAt(i) - '0';
            if (a == b) {
                bulls++;
                continue;
            }
            if (diff[a]++ < 0) cows++;
            if (diff[b]-- > 0) cows++;
        }
        return bulls + "A" + cows + "B";
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
