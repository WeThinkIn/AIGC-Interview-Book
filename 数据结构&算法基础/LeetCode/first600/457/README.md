# 457. 环形数组是否存在循环

中等 · 算法 · [原题](https://leetcode.cn/problems/circular-array-loop/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../456/README.md) · [下一题](../458/README.md)

环形数组给出带方向的跳步，判断是否存在方向一致且长度大于一的循环。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/circular-array-loop/submissions/764050457/) | 46/46 | 0 ms | 100.00% | 19 MB | 85.19% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 同向快慢指针与原地清理

固定起点的方向，用快慢指针搜索，只沿同向边移动并排除自环。若无法形成环，把本次可达的同向路径逐项标零。

### 为什么成立

同向图中每个点的后继唯一，快慢指针相遇等价于进入合法环。失败路径上的点继续走也只会遇到相同终点，可安全排除，故总扫描次数为线性。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

清理前先算出下一下标。输入原本不含零，零可用作排除标记，数组将被修改。

### Python 3

```python
class Solution:
    def circularArrayLoop(self, nums):
        n = len(nums)
        for start in range(n):
            if not nums[start]:
                continue
            sign = nums[start]

            def step(i):
                if i < 0 or nums[i] * sign <= 0:
                    return -1
                j = (i + nums[i]) % n
                return j if j != i else -1

            slow = fast = start
            while True:
                slow = step(slow)
                fast = step(step(fast))
                if slow < 0 or fast < 0:
                    break
                if slow == fast:
                    return True
            i = start
            while nums[i] * sign > 0:
                j = (i + nums[i]) % n
                nums[i] = 0
                i = j
        return False
```

## C++ 与 Java 的实现细节

用快慢指针沿同一方向移动，每一步都排除反向跳转和单点自环。若从某个起点失败，就把本轮同方向访问的路径清零，后续起点不会重复扫描。时间 O(n)，额外空间 O(1)，会修改输入。

### C++

```cpp
class Solution {
    int step(const vector<int>& a, int i, bool pos) {
        if (i < 0 || a[i] == 0 || (a[i] > 0) != pos) return -1;
        int n = a.size(), j = ((i + a[i]) % n + n) % n;
        return j == i ? -1 : j;
    }

public:
    bool circularArrayLoop(vector<int>& nums) {
        int n = nums.size();
        for (int i = 0; i < n; i++) {
            if (nums[i] == 0) continue;
            bool pos = nums[i] > 0;
            int a = i, b = i;
            while (true) {
                a = step(nums, a, pos);
                b = step(nums, step(nums, b, pos), pos);
                if (a < 0 || b < 0) break;
                if (a == b) return true;
            }
            int x = i;
            while (x >= 0 && nums[x] != 0 && (nums[x] > 0) == pos) {
                int next = step(nums, x, pos);
                nums[x] = 0;
                x = next;
            }
        }
        return false;
    }
};
```

### Java

```java
class Solution {
    private int step(int[] a, int i, boolean pos) {
        if (i < 0 || a[i] == 0 || (a[i] > 0) != pos) return -1;
        int n = a.length, j = ((i + a[i]) % n + n) % n;
        return j == i ? -1 : j;
    }
    public boolean circularArrayLoop(int[] nums) {
        int n = nums.length;
        for (int i = 0; i < n; i++) {
            if (nums[i] == 0) continue;
            boolean pos = nums[i] > 0;
            int a = i, b = i;
            while (true) {
                a = step(nums, a, pos);
                b = step(nums, step(nums, b, pos), pos);
                if (a < 0 || b < 0) break;
                if (a == b) return true;
            }
            int x = i;
            while (x >= 0 && nums[x] != 0 && (nums[x] > 0) == pos) {
                int next = step(nums, x, pos);
                nums[x] = 0;
                x = next;
            }
        }
        return false;
    }
}
```

## 本地复核

Python 3 通过 3 + 65 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
