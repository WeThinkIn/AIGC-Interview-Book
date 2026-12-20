# 437. 路径总和 III

Hot 100 · 第 48 题 · 二叉树

中等 · 算法 · [原题](https://leetcode.cn/problems/path-sum-iii/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../105/README.md) · [下一题](../236/README.md)

统计树中向下延伸、节点值之和等于目标的路径条数，起点和终点都可以在树内部。

**数据范围与要求**　树可为空，最多 1,000 个节点。节点值的绝对值可达 10⁹，目标绝对值最多 1,000。自上而下的路径和可能达到 10¹²，需要足够宽的累加类型。

Python 3 本次推荐[对照解](variant.py)。与内存击败率最高的版本相比，时间击败率高 25.76 个百分点，内存击败率低 10.10 个百分点。若优先内存，可看[基础解](main.py)。

C++ 本次推荐[对照解](alternative.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[第三解](Extended.java)。与内存击败率最高的版本相比，时间击败率高 49.91 个百分点，内存击败率低 27.25 个百分点。若优先内存，可看[基础解](Solution.java)。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/path-sum-iii/submissions/764028930/) | 130/130 | 5 ms | 68.93% | 19.6 MB | 89.47% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/path-sum-iii/submissions/764236516/) | 130/130 | 3 ms | 94.69% | 19.9 MB | 79.37% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/path-sum-iii/submissions/764185945/) | 130/130 | 6 ms | 71.13% | 20.6 MB | 31.65% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/path-sum-iii/submissions/764236533/) | 130/130 | 0 ms | 100.00% | 18.4 MB | 98.83% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/path-sum-iii/submissions/764186003/) | 130/130 | 5 ms | 50.09% | 45.6 MB | 40.84% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/path-sum-iii/submissions/764236552/) | 130/130 | 4 ms | 62.33% | 45.7 MB | 27.99% |
| [Java · 第三解](Extended.java) | [官网通过](https://leetcode.cn/problems/path-sum-iii/submissions/764237519/) | 130/130 | 2 ms | 100.00% | 45.8 MB | 13.59% |

</div>

## 只统计当前根路径上的前缀和

沿根到当前节点维护前缀和 S。进入节点时，查找前缀 S−target 在当前祖先路径上的出现次数，再登记 S。退出节点时撤销这次登记。

### 手推一例

输入为 `root = [1,1,1,1]`，`targetSum = 2`。树按层列出，null 表示空位。

输出 `3`。

所有节点的值都是 1，目标为 2，每条父子边恰好给出一条路径。三条边对应三种选择。处理完左子树必须撤销其前缀计数，不能跨到兄弟分支拼路径。

### 为什么成立

每个满足条件的祖先前缀都唯一确定一个以当前节点结尾的区间。退出时减回计数，保证其他分支的前缀不会被误用。删除归零键后，字典只保留当前路径的信息。

时间复杂度为 `期望 O(n)`，辅助空间为 `O(h)`。

### 边界条件

初始前缀和零必须计一次，才能覆盖从根出发的路径。全零链上长度为 n 时应有 n(n+1)/2 条目标为零的路径。

### 如何选解法

前缀表里只应统计当前祖先链。离开一棵子树后若不减回计数，就可能把两条兄弟路径拼起来。前缀和可能超过 32 位，即使最终的路径条数很小，C++ 和 Java 中间累加也要使用 64 位整数。

### Python 3 · 基础解

```python
class Solution:
    def pathSum(self, root, targetSum):
        prefixes = {0: 1}
        result = 0
        stack = [(root, 0, False)] if root else []
        while stack:
            node, total, leave = stack.pop()
            if leave:
                prefixes[total] -= 1
                if prefixes[total] == 0:
                    del prefixes[total]
                continue
            total += node.val
            result += prefixes.get(total - targetSum, 0)
            prefixes[total] = prefixes.get(total, 0) + 1
            stack.append((node, total, True))
            if node.right:
                stack.append((node.right, total, False))
            if node.left:
                stack.append((node.left, total, False))
        return result
```

## Python 3 · 递归复用前缀和，长路径改用显式栈

访问节点时根据当前路径前缀和计数，离开时撤销登记，左右子树就不会相互污染。到达 256 层时把当前子树交给显式栈处理，仍与祖先共享同一张前缀表。每个节点进入、退出各一次。期望时间 O(n)，辅助空间 O(h)。

### Python 3 · 对照解

```python
class Solution:
    def pathSum(self, root, targetSum):
        counts = {0: 1}
        get = counts.get

        def remove(value):
            if counts[value] == 1:
                del counts[value]
            else:
                counts[value] -= 1

        def rest(p, total):
            tasks = [(p, total)]
            answer = 0
            while tasks:
                node, v = tasks.pop()
                if node is None:
                    remove(v)
                    continue
                v += node.val
                answer += get(v - targetSum, 0)
                counts[v] = get(v, 0) + 1
                tasks.append((None, v))
                if node.right:
                    tasks.append((node.right, v))
                if node.left:
                    tasks.append((node.left, v))
            return answer

        def visit(p, prev, depth):
            if not p:
                return 0
            if depth == 256:
                return rest(p, prev)
            current = prev + p.val
            found = get(current - targetSum, 0)
            counts[current] = get(current, 0) + 1
            if p.left:
                found += visit(p.left, current, depth + 1)
            if p.right:
                found += visit(p.right, current, depth + 1)
            remove(current)
            return found

        return visit(root, 0, 0)
```

## C++ 与 Java 的实现细节

哈希表只保留当前祖先路径上的 64 位前缀和。进入节点前先查差值，离开时撤销本次计数，避免串到兄弟子树。期望时间 O(n)，空间 O(h)。

### C++ · 基础解

```cpp
class Solution {
    int visit(TreeNode* p, long long sum, int target, unordered_map<long long, int>& count) {
        if (!p) return 0;
        sum += p->val;
        auto it = count.find(sum - target);
        int ans = it == count.end() ? 0 : it->second;
        ++count[sum];
        ans += visit(p->left, sum, target, count);
        ans += visit(p->right, sum, target, count);
        if (--count[sum] == 0) count.erase(sum);
        return ans;
    }

public:
    int pathSum(TreeNode* root, int targetSum) {
        unordered_map<long long, int> count{{0, 1}};
        return visit(root, 0, targetSum, count);
    }
};
```

## C++ · 复用前缀和的散列槽，集中统计重复值

维护从根到当前节点的前缀和出现次数。用连续数组保存完整的 64 位前缀和及其计数，查询不插入新键，离开节点时只撤销本次计数。即使同一前缀出现上千次，命中后也只读一个计数。题设至多 1,000 个节点，故 2,048 个槽位可容纳所有不同前缀。均匀散列时期望时间 O(n)，最坏 O(n²)，表和调用栈的额外空间 O(B+h)，B 为槽位数。

### C++ · 对照解

```cpp
class Solution {
    long long keys[2048];
    bool used[2048];
    int counts[2048];
    int slot(long long x) {
        auto h = static_cast<unsigned long long>(x) * 0x9e3779b97f4a7c15ULL;
        int i = h >> 53;
        while (used[i] && keys[i] != x)
            i = (i + 1) & 2047;
        return i;
    }
    int paths(TreeNode* node, long long total, int goal) {
        if (!node) return 0;
        total += node->val;
        int answer = counts[slot(total - goal)];
        int i = slot(total);
        keys[i] = total;
        used[i] = true;
        ++counts[i];
        answer += paths(node->left, total, goal);
        answer += paths(node->right, total, goal);
        --counts[i];
        return answer;
    }

public:
    int pathSum(TreeNode* root, int targetSum) {
        fill(begin(used), end(used), false);
        fill(begin(counts), end(counts), 0);
        used[0] = true;
        keys[0] = 0;
        counts[0] = 1;
        return paths(root, 0, targetSum);
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    private int visit(TreeNode p, long sum, int target, Map<Long, Integer> count) {
        if (p == null)
            return 0;
        sum += p.val;
        int ans = count.getOrDefault(sum - target, 0);
        count.merge(sum, 1, Integer::sum);
        ans += visit(p.left, sum, target, count);
        ans += visit(p.right, sum, target, count);
        int v = count.get(sum) - 1;
        if (v == 0)
            count.remove(sum);
        else
            count.put(sum, v);
        return ans;
    }
    public int pathSum(TreeNode root, int targetSum) {
        Map<Long, Integer> count = new HashMap<>();
        count.put(0L, 1);
        return visit(root, 0L, targetSum, count);
    }
}
```

## Java · 复用前缀和的散列槽，集中统计重复值

维护从根到当前节点的前缀和出现次数。用连续数组保存完整的 64 位前缀和及其计数，查询不插入新键，离开节点时只撤销本次计数。即使同一前缀出现上千次，命中后也只读一个计数。题设至多 1,000 个节点，故 2,048 个槽位可容纳所有不同前缀。均匀散列时期望时间 O(n)，最坏 O(n²)，表和调用栈的额外空间 O(B+h)，B 为槽位数。

### Java · 对照解

```java
class Solution {
    private long[] keys = new long[2048];
    private boolean[] used = new boolean[2048];
    private int[] counts = new int[2048];
    private int slot(long x) {
        long y = x * 0x9e3779b97f4a7c15L;
        int i = (int) (y >>> 53);
        while (used[i] && keys[i] != x)
            i = (i + 1) & 2047;
        return i;
    }
    private int paths(TreeNode node, long total, int goal) {
        if (node == null) return 0;
        total += node.val;
        int answer = counts[slot(total - goal)];
        int i = slot(total);
        keys[i] = total;
        used[i] = true;
        counts[i]++;
        answer += paths(node.left, total, goal) + paths(node.right, total, goal);
        counts[i]--;
        return answer;
    }
    public int pathSum(TreeNode root, int targetSum) {
        Arrays.fill(used, false);
        Arrays.fill(counts, 0);
        used[0] = true;
        keys[0] = 0;
        counts[0] = 1;
        return paths(root, 0L, targetSum);
    }
}
```

## Java · 按深度保存前缀，离开节点时恢复桶首

每一层递归占一个槽，存下到达该节点的 64 位前缀和以及它在当前路径上的累计出现次数。用桶首下标串起落在同一桶里的前缀，查找时比较完整数值。第一次遇到相同的前缀就能读出当前路径上的总次数。先查累计和减去目标值，再放入当前项，可以避免把长度为零的路径算进去。退出一层时恢复原桶首，兄弟分支就看不到这层数据。第 1 个槽表示根之前的空前缀，0 表示没有记录。题目最多 1,000 个节点，按此上限预留数组，避免装箱和每次回退时删除键。若上限为 H、桶数为 B、实际树高为 h，散列均匀且桶数与上限同阶时，含初始化的期望时间为 O(H+B+n)。严重碰撞时查找总耗时可达 O(nh)。数组和递归栈共占 O(H+B+h) 空间。

### Java · 第三解

```java
class Solution {
    private final int[] head = new int[1024];
    private final long[] key = new long[1002];
    private final int[] next = new int[1002];
    private final int[] count = new int[1002];

    private int bucket(long x) {
        return (int) ((x * 0x9e3779b97f4a7c15L) >>> 54);
    }

    private int frequency(long x) {
        for (int i = head[bucket(x)]; i != 0; i = next[i]) {
            if (key[i] == x) return count[i];
        }
        return 0;
    }

    private int visit(TreeNode node, int i, long sum, int target) {
        sum += node.val;
        int paths = frequency(sum - target);
        int b = bucket(sum), old = head[b];
        key[i] = sum;
        count[i] = (target == 0 ? paths : frequency(sum)) + 1;
        next[i] = (old != 0 && key[old] == sum) ? next[old] : old;
        head[b] = i;
        if (node.left != null) paths += visit(node.left, i + 1, sum, target);
        if (node.right != null) paths += visit(node.right, i + 1, sum, target);
        head[b] = old;
        return paths;
    }

    public int pathSum(TreeNode root, int targetSum) {
        if (root == null) return 0;
        head[0] = 1;
        count[1] = 1;
        return visit(root, 2, 0L, targetSum);
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组、Java · 第三解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 41,220 组输入用于[专项测试](../check_trees.py)。在 Hot 100 目录运行 `python3 -B check_trees.py --only 437` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
