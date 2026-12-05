#!/usr/bin/env node
// Executes the installed 26.51201.41126 modules with controlled dependencies.
// This verifies menu logic, not a rendered webview or service provider execution.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';

const root = process.argv[2];
if (!root) throw new Error('Usage: node verify_picker.mjs <extension-dir>');
const read = relative => fs.readFileSync(path.join(root, relative), 'utf8');
const packageInfo = JSON.parse(read('package.json'));
assert.equal(packageInfo.publisher, 'openai');
assert.equal(packageInfo.name, 'chatgpt');
assert.equal(packageInfo.version, '26.51201.41126');
const runtimeName = read('webview/index.html').match(/assets\/(348410\.[a-f0-9]+\.js)/)[1];
const runtime = read('webview/assets/' + runtimeName);
const chunks = {};
function modules(id) {
  const hash = runtime.match(new RegExp('(?<!\\d)' + id + ':"([a-f0-9]+)"'))[1];
  const file = `webview/assets/async/${id}.${hash}.js`;
  chunks[id] = file;
  const source = read(file).replaceAll('export const ', 'const ').replaceAll('import.meta', '({})');
  return vm.runInNewContext(source + '\n;__webpack_modules__;', {}, {timeout: 10000});
}
function load(mods, id, deps = {}) {
  const out = {};
  const require = key => {
    assert.ok(key in deps, `Unexpected dependency ${key} in ${id}`);
    return deps[key];
  };
  require.d = (target, getters, values) => {
    for (const [key, get] of Object.entries(getters)) Object.defineProperty(target, key, {get});
    Object.assign(target, values);
  };
  mods[id]({}, out, require);
  return out;
}

const types = modules(31059);
const levels = load(types, 'dl1g');
const validation = load(types, 'FQih', {dl1g: levels});
const defaults = load(types, 'WPra', {dl1g: levels, ASxG: {k5n: options => ({options})}});
const speed = load(types, 'eWgO');
const common = modules(620631);
const hooks = modules(808178);
const preferences = modules(868997);
const picker = modules(212434);

function enabled(signedIn = false, configured = defaults.r) {
  const account = Symbol('account'), user = Symbol('user'), visibility = Symbol('visibility');
  const prefs = load(preferences, 'Q3tq', {
    Q840: {un: (_, callback) => callback}, gQiJ: {KYW: {enabledReasoningEfforts: {}}},
    FQih: validation, Dgwo: {}, tl5a: {}, YWOa: {}, SPnB: {chatGptAuthenticatedUserId$: user},
    axVx: {Sk: account, s6: visibility}, OWtl: {u: {}}, bSsF: {},
    RxZZ: {CN: () => configured}, vLsY: {},
  });
  const get = key => {
    if (key === account || key === user) return signedIn ? 'signed-in' : null;
    if (key === visibility) return {data: {reasoningEffortVisibility: {enabled: ['low', 'high']}}};
    if (typeof key === 'function') return key({get});
    throw new Error('Unexpected atom');
  };
  return prefs.pN({get});
}
const localEnabled = enabled();
assert.ok(localEnabled.has('max'), 'Max is still absent from local enabled reasoning efforts');
assert.deepEqual([...enabled(true)], ['low', 'high']);
assert.deepEqual([...enabled(false, ['medium'])], ['medium', 'max']);

const modelFilter = load(common, 'Xvtr', {FQih: validation}).a;
const selection = load(picker, 'hI9J', {FQih: validation, WPra: defaults, ER5p: {}});
const menuPredicate = picker.cyhU.toString().match(
  /te=(e=>\{let\{reasoningEffort:t\}=e;return nE\.has\(t\)\})/
)[1];
const menuFilter = vm.runInNewContext('(' + menuPredicate + ')', {nE: localEnabled});
const model = {
  model: 'picker-verification-fixture', hidden: false, isDefault: true, defaultReasoningEffort: 'low',
  supportedReasoningEfforts: ['low', 'medium', 'high', 'xhigh', 'max', 'ultra'].map(
    reasoningEffort => ({reasoningEffort, description: reasoningEffort})
  ),
  serviceTiers: [{id: 'priority', name: 'Fast'}, {id: 'ultrafast', name: 'Ultrafast'}],
};
function filtered(candidate) {
  return modelFilter({models: [candidate], defaultModel: candidate.model, authMethod: null,
    availableModels: new Set(), enabledReasoningEfforts: localEnabled, hasConfiguredModelCatalog: true,
    isCustomModelProvider: true, includeUltraReasoningEffort: true, useHiddenModels: false}).models;
}
const models = filtered(model);
const menu = selection.uR(models, model.model).filter(menuFilter);
assert.ok(menu.some(item => item.reasoningEffort === 'max'), 'Final menu still excludes Max');
assert.equal(selection.MW(models[0], localEnabled, 'max'), 'max', 'Selecting Max falls back');
const limited = {...model, supportedReasoningEfforts: model.supportedReasoningEfforts.filter(
  item => item.reasoningEffort !== 'max')};
assert.ok(!selection.uR(filtered(limited), model.model).filter(menuFilter).some(
  item => item.reasoningEffort === 'max'), 'Unsupported model acquired Max');

function speedHook(auth, requirements) {
  return load(hooks, 'ipV4', {
    QosV: {c: length => Array(length)},
    Q840: {Ul: () => 'local', _U: () => ({data: requirements, isPending: false})},
    eWgO: speed, tl5a: {Dc: {}}, h6fL: {tn: () => auth}, B81s: {b9: {}},
  }).U({hostId: 'local'}).serviceTierAccess;
}
async function speedQuery(auth, requirements) {
  return load(common, 'G4w3', {
    eWgO: speed, mGK9: {s: async () => auth.authMethod},
    B81s: {Wr: async () => requirements, b9: {}},
    Dgwo: {V: () => ({sendRequest: async method => {
      assert.equal(method, 'account/read');
      return {account: null, requiresOpenaiAuth: auth.requiresAuth};
    }})},
  }).q({query: {setData: () => {}}}, 'local');
}
function expectSpeed(access, fast, ultrafast) {
  assert.ok(access, 'Speed access was filtered out');
  assert.equal(access.fast, fast);
  assert.equal(access.ultrafast, ultrafast);
  assert.equal(speed.E_(model, 'priority', access), fast ? 'priority' : null);
  assert.equal(speed.E_(model, 'ultrafast', access), ultrafast ? 'ultrafast' : null);
}
const unrestricted = {requirements: null};
const custom = {authMethod: null, requiresAuth: false};
for (const auth of [custom, {authMethod: 'apikey'}, {authMethod: 'chatgpt'}]) {
  expectSpeed(speedHook(auth, unrestricted), true, true);
  expectSpeed(await speedQuery(auth, unrestricted), true, true);
}
for (const [requirements, fast, ultrafast] of [
  [{requirements: {featureRequirements: {fast_mode: false, ultrafast_mode: false}}}, false, false],
  [{requirements: {featureRequirements: {fast_mode: false}}}, false, false],
  [{supportsIndependentSpeedModes: true, requirements: {featureRequirements: {fast_mode: false}}}, false, true],
  [{requirements: {featureRequirements: {ultrafast_mode: false}}}, true, false],
]) {
  expectSpeed(speedHook(custom, requirements), fast, ultrafast);
  expectSpeed(await speedQuery(custom, requirements), fast, ultrafast);
}
for (const auth of [{authMethod: null, requiresAuth: true}, {authMethod: 'copilot', requiresAuth: true}]) {
  assert.equal(speedHook(auth, unrestricted), null);
  assert.equal(await speedQuery(auth, unrestricted), null);
}

const hostSource = read('out/extension.js');
const hostStart = hostSource.indexOf('function U3e(');
const hostEnd = hostSource.indexOf('async function q3e(', hostStart);
assert.ok(hostStart >= 0 && hostEnd > hostStart, 'Host function boundaries did not match');
const hostFactory = vm.runInNewContext('(' + hostSource.slice(hostStart, hostEnd) + ')', {
  B3e: async (_client, _logger, _model, check) => check(),
});
async function hostAccess(account, copilot = false) {
  const manager = {getHostId: () => 'local', getAccount: async () => account,
    getConversation: () => null, getThreadModelProvider: () => 'custom'};
  const runtime = {isUsingCopilotInference: async () => copilot};
  return hostFactory(manager, {runtime}, () => {}, () => {}).readServiceTier(null);
}
for (const account of [
  {account: null, requiresOpenaiAuth: false},
  {account: {type: 'apiKey'}, requiresOpenaiAuth: true},
  {account: {type: 'chatgpt'}, requiresOpenaiAuth: true},
]) assert.equal(await hostAccess(account), true);
assert.equal(await hostAccess({account: null, requiresOpenaiAuth: true}), false);
assert.equal(await hostAccess({account: null, requiresOpenaiAuth: false}, true), false);

console.log(JSON.stringify({
  version: packageInfo.version, runtime: runtimeName, chunks,
  menu: menu.map(item => item.reasoningEffort), selectedMaxPreserved: true,
  unsupportedMaxExcluded: true, signedInPreferencesPreserved: true,
  speedMenuAndQueryPassed: true, speedRestrictionsPreserved: true, hostSpeedReadPassed: true,
  renderedUiVerified: false,
}, null, 2));
