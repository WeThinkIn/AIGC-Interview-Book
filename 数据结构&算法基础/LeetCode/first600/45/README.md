# 45. 跳跃游戏 II

中等 · 算法 · [原题](https://leetcode.cn/problems/jump-game-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../44/README.md) · [下一题](../46/README.md)

保证终点可达，求到达终点所需的最少跳跃次数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/jump-game-ii/submissions/764030273/) | 111/111 | 3 ms | 92.07% | 19.9 MB | 46.49% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/jump-game-ii/submissions/764169015/) | 111/111 | 0 ms | 100.00% | 20 MB | 99.95% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/jump-game-ii/submissions/764169064/) | 111/111 | 1 ms | 99.80% | 46.8 MB | 5.62% |

</div>

## 把每次跳跃可达的位置压缩成一层

border 表示当前跳数能够到达的最远位置，reach 表示再跳一步能够覆盖的最远位置。扫描到 border 就完成这一层，跳数加一并扩到 reach。

### 为什么成立

在当前边界之前，所有可作为下一跳起点的位置都已被考察。它们的最远落点决定了下一层的完整覆盖范围。第一次覆盖终点的层数就是最少跳数。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

只需扫描到倒数第二个位置，不能在终点额外增加一次跳跃。若输入不保证可达，还要检查边界是否停滞。

### Python 3

```python
class Solution:
    def jump(self, nums):
        jumps = border = reach = 0
        for i in range(len(nums) - 1):
            reach = max(reach, i + nums[i])
            if i == border:
                jumps += 1
                border = reach
                if border >= len(nums) - 1:
                    break
        return jumps
```

## C++ 与 Java 的实现细节

把同样步数能到达的位置视为一层。在层内更新能触及的最远点，走到边界才增加一次跳跃。时间 O(n)，额外空间 O(1)。

### C++

```cpp
class Solution {
public:
    int jump(vector<int>& nums) {
        int end = 0, reach = 0, steps = 0, n = nums.size();
        for (int i = 0; i < n - 1; i++) {
            reach = max(reach, i + nums[i]);
            if (i == end) {
                steps++;
                end = reach;
                if (end >= n - 1) break;
            }
        }
        return steps;
    }
};
```

### Java

```java
class Solution {
    public int jump(int[] nums) {
        int end = 0, reach = 0, steps = 0, n = nums.length;
        for (int i = 0; i < n - 1; i++) {
            reach = Math.max(reach, i + nums[i]);
            if (i == end) {
                steps++;
                end = reach;
                if (end >= n - 1)
                    break;
            }
        }
        return steps;
    }
}
```

## 本地复核

Python 3 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
