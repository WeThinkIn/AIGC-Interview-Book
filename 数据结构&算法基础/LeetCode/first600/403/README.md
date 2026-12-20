# 403. 青蛙过河

困难 · 算法 · [原题](https://leetcode.cn/problems/frog-jump/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../402/README.md) · [下一题](../404/README.md)

青蛙首跳一步，以后每次跳长至多增减一，判断能否落到最后一块石头。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/frog-jump/submissions/764047937/) | 57/57 | 96 ms | 65.52% | 21 MB | 64.83% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/frog-jump/submissions/764159649/) | 57/57 | 6 ms | 100.00% | 19.5 MB | 100.00% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按落点保存所有可达的上一步跳长

按坐标从小到大遍历石头，把可达跳长传播到后续三个可能落点。每个落点用集合去重，命中终点就停止。

### 为什么成立

跳跃只向前，所以处理当前石头时所有前驱已处理完毕。两个方案若落点和跳长都相同，后续选择完全一致。第 i 块前的间距超过 i 时任何路径都跨不过去。

时间复杂度为 `最坏 O(n²)`，辅助空间为 `最坏 O(n²)`。

### 边界条件

从零号石头以跳长零起步，下一跳只能为一。必须过滤距离零，避免在原地重复扩展。

### Python 3 · 基础解

```python
class Solution:
    def canCross(self, stones):
        if stones[1] != 1:
            return False
        if any(stones[i] - stones[i - 1] > i for i in range(2, len(stones))):
            return False
        target = stones[-1]
        steps = {x: set() for x in stones}
        steps[0].add(0)
        for x in stones:
            for k in steps[x]:
                for d in (k + 1, k, k - 1):
                    if d <= 0:
                        continue
                    y = x + d
                    if y == target:
                        return True
                    if y in steps:
                        steps[y].add(d)
        return False
```

## 优先尝试长跳的显式深度搜索

先排除第一跳和过大间隙。用栈记录石头位置与到达步长，把较大的下一跳最后压栈，使其较早被检查。

后续可走的三种步长仅依赖当前位置和上次步长，重复状态不必再次探索。若存在可达路径，搜索必能找到，优先长跳仅影响访问次序。

时间为 最坏 O(n²) 期望时间，辅助空间为 O(n²)。第一跳必须是一。第 i 块石头之前至多累积 i 次加速，因此相邻间隙超过 i 时无解。

### Python 3 · 对照解

```python
class Solution:
    def canCross(self, stones):
        if stones[1] != 1:
            return False
        for i in range(2, len(stones)):
            if stones[i] - stones[i - 1] > i:
                return False
        end = stones[-1]
        land = set(stones)
        seen = {(1, 1)}
        stack = [(1, 1)]
        while stack:
            x, k = stack.pop()
            if x == end:
                return True
            for step in (k - 1, k, k + 1):
                if step > 0 and x + step in land:
                    state = (x + step, step)
                    if state not in seen:
                        stack.append(state)
                        seen.add(state)
        return False
```

## C++ 与 Java 的实现细节

状态表示能否以某个步长落到指定石头上。从近到远枚举上一块石头，若距离已经超过上一位置可达的最大下一跳，后面的候选全可跳过。时间和空间上界 O(n²)。

### C++

```cpp
class Solution {
public:
    bool canCross(vector<int>& stones) {
        int n = stones.size();
        if (stones[1] != 1) return false;
        vector<vector<char>> dp(n, vector<char>(n + 2));
        dp[0][0] = 1;
        for (int i = 1; i < n; i++) {
            if (stones[i] - stones[i - 1] > i) return false;
            for (int j = i - 1; j >= 0; j--) {
                int k = stones[i] - stones[j];
                if (k > j + 1) break;
                if (dp[j][k - 1] || dp[j][k] || dp[j][k + 1]) {
                    if (i == n - 1) return true;
                    dp[i][k] = 1;
                }
            }
        }
        return false;
    }
};
```

### Java

```java
class Solution {
    public boolean canCross(int[] stones) {
        int n = stones.length;
        if (stones[1] != 1) return false;
        boolean[][] dp = new boolean[n][n + 2];
        dp[0][0] = true;
        for (int i = 1; i < n; i++) {
            if (stones[i] - stones[i - 1] > i) return false;
            for (int j = i - 1; j >= 0; j--) {
                int k = stones[i] - stones[j];
                if (k > j + 1) break;
                if (dp[j][k - 1] || dp[j][k] || dp[j][k + 1]) {
                    if (i == n - 1) return true;
                    dp[i][k] = true;
                }
            }
        }
        return false;
    }
}
```

## 本地复核

基础解 通过 2 + 65 组、对照解 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
