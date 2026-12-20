# 473. 火柴拼正方形

中等 · 算法 · [原题](https://leetcode.cn/problems/matchsticks-to-square/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../472/README.md) · [下一题](../474/README.md)

判断能否将所有火柴恰好分成四组且每组长度之和相等。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/matchsticks-to-square/submissions/764051277/) | 195/195 | 4 ms | 98.45% | 19.8 MB | 13.47% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 以使用掩码逐边填满正方形

先求边长，再按长度降序尝试填满当前边。用掩码记录已用火柴，填满后开始下一边，缓存无法完成的状态。

### 为什么成立

已用火柴总长决定当前边剩余空间，故同一掩码的后续选择相同。新边彼此对称，未用的最长火柴总会属于某条边，可以把那条边放在当前构造。

时间复杂度为 `O(n·2ⁿ)`，辅助空间为 `O(2ⁿ)`。

### 边界条件

总长不是四的倍数或最长火柴超过边长时立即失败。同一层相同长度的选择只尝试一次。

### Python 3

```python
from functools import lru_cache


class Solution:
    def makesquare(self, matchsticks):
        total = sum(matchsticks)
        if total % 4:
            return False
        target = total // 4
        sticks = sorted(matchsticks, reverse=True)
        if sticks[0] > target:
            return False
        n = len(sticks)

        @lru_cache(None)
        def fill(mask, rest):
            if mask == (1 << n) - 1:
                return True
            previous = 0
            for i, x in enumerate(sticks):
                bit = 1 << i
                if mask & bit or x > rest or x == previous:
                    continue
                if fill(mask | bit, rest - x if rest > x else target):
                    return True
                previous = x
                if rest == target:
                    break
            return False

        return fill(0, target)
```

## C++ 与 Java 的实现细节

先检查总长能否被四整除，按从长到短的顺序尝试放置。当前长度相同的边是等价选择，同层只试一次。所有火柴都放入且每边不超限，四条边就必定相等。最坏时间 O(4^n)，栈空间 O(n)。

### C++

```cpp
class Solution {
    bool fillSides(const vector<int>& a, int i, int side[], int target) {
        if (i < 0) return true;
        int x = a[i];
        for (int k = 0; k < 4; k++) {
            bool used = false;
            for (int j = 0; j < k; j++)
                if (side[k] == side[j]) used = true;
            if (used || side[k] + x > target) continue;
            side[k] += x;
            if (fillSides(a, i - 1, side, target)) return true;
            side[k] -= x;
            if (side[k] == 0) break;
        }
        return false;
    }

public:
    bool makesquare(vector<int>& matchsticks) {
        int sum = accumulate(matchsticks.begin(), matchsticks.end(), 0);
        if (sum % 4) return false;
        sort(matchsticks.begin(), matchsticks.end());
        int side[4] = {};
        return fillSides(matchsticks, (int)matchsticks.size() - 1, side, sum / 4);
    }
};
```

### Java

```java
class Solution {
    private boolean fillSides(int[] a, int i, int[] side, int target) {
        if (i < 0) return true;
        int x = a[i];
        for (int k = 0; k < 4; k++) {
            boolean used = false;
            for (int j = 0; j < k; j++)
                if (side[k] == side[j]) used = true;
            if (used || side[k] + x > target) continue;
            side[k] += x;
            if (fillSides(a, i - 1, side, target)) return true;
            side[k] -= x;
            if (side[k] == 0) break;
        }
        return false;
    }
    public boolean makesquare(int[] matchsticks) {
        int sum = 0;
        for (int x : matchsticks)
            sum += x;
        if (sum % 4 != 0) return false;
        Arrays.sort(matchsticks);
        return fillSides(matchsticks, matchsticks.length - 1, new int[4], sum / 4);
    }
}
```

## 本地复核

Python 3 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
