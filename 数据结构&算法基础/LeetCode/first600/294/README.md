# 294. 翻转游戏 II

中等 · 算法 · [原题](https://leetcode.cn/problems/flip-game-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../293/README.md) · [下一题](../295/README.md)

双方轮流消去相邻加号，无法操作的一方输，判断先手能否必胜。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0294.Flip%20Game%20II/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 按加号段计算独立博弈的异或和

减号会永久隔开相邻的加号段。按长度递增计算每种单段的 Grundy 数，枚举消去一对后左右段的异或值，再取未出现的最小非负值。

### 为什么成立

每次移动只操作一段，并把它分成互不影响的两段。由 Sprague-Grundy 定理，整体状态等于各段值的异或，非零时先手能走到零状态。

时间复杂度为 `O(n+L²)，L 为最长加号段长度`，辅助空间为 `O(n+L)`。

### 边界条件

长度零或一的段不能移动，博弈值均为零。

### Python 3

```python
class Solution:
    def canWin(self, currentState):
        runs = [len(x) for x in currentState.split("-") if x]
        g = [0] * (max(runs, default=0) + 1)
        for size in range(2, len(g)):
            nxt = {g[i] ^ g[size - 2 - i] for i in range(size - 1)}
            while g[size] in nxt:
                g[size] += 1
        v = 0
        for size in runs:
            v ^= g[size]
        return v != 0
```

## C++ 与 Java 的实现细节

减号分隔出互不影响的加号连续段。翻转相邻两枚加号会把一段拆成两段，后继局面的 Grundy 数由两段异或得到。取最小未出现非负数建表，最后检查各段异或是否非零。时间 O(n²)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    bool canWin(string currentState) {
        int n = currentState.size();
        vector<int> sg(n + 1), seen(2 * n + 2);
        for (int len = 2; len <= n; len++) {
            for (int i = 0; i <= len - 2; i++)
                seen[sg[i] ^ sg[len - i - 2]] = len;
            while (seen[sg[len]] == len)
                sg[len]++;
        }
        int ans = 0, run = 0;
        for (int i = 0; i < n; i++) {
            if (currentState[i] == '+')
                run++;
            else {
                ans ^= sg[run];
                run = 0;
            }
        }
        return (ans ^ sg[run]) != 0;
    }
};
```

### Java

```java
class Solution {
    public boolean canWin(String currentState) {
        int n = currentState.length();
        int[] sg = new int[n + 1], seen = new int[2 * n + 2];
        for (int len = 2; len <= n; len++) {
            for (int i = 0; i <= len - 2; i++)
                seen[sg[i] ^ sg[len - i - 2]] = len;
            while (seen[sg[len]] == len)
                sg[len]++;
        }
        int ans = 0, run = 0;
        for (int i = 0; i < n; i++) {
            if (currentState.charAt(i) == '+')
                run++;
            else {
                ans ^= sg[run];
                run = 0;
            }
        }
        return (ans ^ sg[run]) != 0;
    }
}
```

## 本地复核

Python 3 通过 2047 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
